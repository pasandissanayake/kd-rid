from models.base_model import BaseModel
from teachers.teacher import Teacher, REDTeacherFilter
from students.basstudent_student import BaselineStudent
from students.base_student import REDStudentFilter


class TEDStudent(BaseModel):
    def __init__(self,
                num_classes:float,
                is_logging:bool,
                temperature:float,
                lr:float,
                init_method:str,
                teacher:Teacher,
                trained_student:BaselineStudent,
                red_tf:REDTeacherFilter,
                noise_fraction:float,
                noise_std:float,
                noise_is_replace:bool,
                alpha:list,
                late_kd_epoch:int,
                save_reps_path:str,
                save_interval:int):
        super().__init__(num_classes=num_classes, 
                         is_logging=is_logging, 
                         save_reps_path=save_reps_path,
                         save_interval=save_interval)

        self.automatic_optimization = False

        self.ordinary_loss = tm.MeanMetric()
        self.distillation_loss = tm.MeanMetric()
                
        self.temp = temperature
        self.lr = lr
        self.alpha = alpha
        self.late_kd_epoch = late_kd_epoch
        self.gradient_clip = None

        self.model = trained_student

        self.red_sf = REDStudentFilter(init_method=init_method, num_classes=num_classes, with_classification_head=True)
        init_model_weights(self, method=init_method)
        if red_tf is None:
            print(f'No pretrained teacher-filter provided. Initializing one..')
            self.red_tf = REDTeacherFilter(num_classes=num_classes,
                                           is_logging=is_logging,
                                           lr=lr,
                                           init_method=init_method,
                                           teacher=teacher,
                                           noise_fraction=noise_fraction,
                                           noise_std=noise_std,
                                           noise_is_replace=noise_is_replace,
                                           with_classification_head=True)
            self.pretrained_red_tf = False
        else:
            print(f'Using pretrained teacher-filter.')
            self.red_tf = red_tf
            self.red_tf.freeze()
            self.pretrained_red_tf = True

        self.teacher = teacher
        self.teacher.eval()
        self.teacher.freeze()

    
    def get_loss_fn(self, batch, batch_idx, expand=None):      
        def loss_fn(y, labels):
            ordinary_loss = F.cross_entropy(y['preds'], labels)

            distill_loss = torch.mean(torch.square(y['sf_reps'][0]-y['tf_reps'][0])) \
                         + torch.mean(torch.square(y['sf_reps'][1]-y['tf_reps'][1])) \
                         + torch.mean(torch.square(y['sf_reps'][2]-y['tf_reps'][2]))
            
            if self.late_kd_epoch is not None and self.current_epoch < self.late_kd_epoch:
                distill_loss = 0
            else:
                distill_loss = distill_loss

            loss = self.alpha[0] * ordinary_loss + self.alpha[1] * distill_loss

            if expand:
                return loss, ordinary_loss, distill_loss
            else:
                return loss
        
        return loss_fn

    def forward(self, x):
        student_out = self.model(x)
        y = student_out['preds']
        inter_layers = student_out['reps']
        z = []
        out_l1, out_l2, out_l3 = inter_layers

               
        # filter outputs
        tf_y = self.red_tf(x)
        sf_y = self.red_sf([out_l1, out_l2, out_l3])
        
        return {
            'preds': y,
            'logits': z,
            'reps': [out_l1, out_l2, out_l3],
            't_reps': tf_y['raw'],
            'tf_reps': tf_y['filter'],
            'tf_preds': tf_y['classifier'],
            'sf_reps': sf_y['filter'],
            'sf_preds': sf_y['classifier']
        }
    
    def configure_optimizers(self):
        def lr_lambda(epoch):
            lr = self.lr
            if self.current_epoch >= 60: lr = lr * 0.2
            if self.current_epoch >= 120: lr = lr * 0.2
            if self.current_epoch >= 160: lr = lr * 0.2
            return lr
        
        stage1_tf_params = self.red_tf.parameters()
        stage1_sf_params = self.red_sf.parameters()
        stage2_params = list(self.model.parameters()) + list(self.red_sf.parameters())

        opt_s1_tf = torch.optim.SGD(stage1_tf_params, lr=self.lr, weight_decay=0.0005, momentum=0.9, nesterov=True)
        opt_s1_sf = torch.optim.SGD(stage1_sf_params, lr=self.lr, weight_decay=0.0005, momentum=0.9, nesterov=True)
        opt_s2 = torch.optim.SGD(stage2_params, lr=self.lr, weight_decay=0.0005, momentum=0.9, nesterov=True)

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt_s2, lr_lambda)
        
        if self.pretrained_red_tf:
            return[opt_s2], [scheduler]
        else:
            return [opt_s1_tf, opt_s1_sf, opt_s2], [scheduler]
        
    def predict_step(self, batch, batch_idx):
        y = self.forward(batch)

        t_reps, s_reps, sf_reps = None, None, None
        if self.save_reps:
            t_reps = [r.cpu() for r in y['t_reps']]
            s_reps = [r.cpu() for r in y['reps']]
            sf_reps = [r.cpu() for r in y['sf_reps']]

        return {
            'preds':y['preds'],
            't_reps': t_reps,
            's_reps': s_reps,
            'sf_reps': sf_reps
        }
    
    def validation_step(self, batch, batch_idx):
        super().validation_step(batch, batch_idx)
        x, labels = batch
        y = self.forward(x)
        expanded_loss_fn = self.get_loss_fn(batch, batch_idx, expand=True)
        loss, ordinary_loss, distillation_loss = expanded_loss_fn(y, labels)
        self.ordinary_loss.update(ordinary_loss)
        self.distillation_loss.update(distillation_loss)
        
    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()

        ordinary_loss_avg = self.ordinary_loss.compute()
        distillation_loss_avg = self.distillation_loss.compute()
        
        self.ordinary_loss.reset()
        self.distillation_loss.reset()

        if self.is_logging:        
            wandb.log({
                        'epoch': self.current_epoch + 1,
                        'ordinary_loss': ordinary_loss_avg, 
                        'distill_loss': distillation_loss_avg
                    })

    def training_step(self, batch, batch_idx):
        if self.pretrained_red_tf:
            super().training_step(batch=batch, batch_idx=batch_idx)
        else:
            x, labels = batch
            opt_s1_tf, opt_s1_sf, opt_s2 = self.optimizers()

            if self.current_epoch % self.steps_per_round < self.tf_steps_per_round:
                # train teacher filter
                self.toggle_optimizer(opt_s1_tf)
                sy = self.forward(x)
                tf_preds = sy['tf_preds']
                
                cce_loss_tf = F.cross_entropy(tf_preds[0], labels) + F.cross_entropy(tf_preds[1], labels) \
                            + F.cross_entropy(tf_preds[2], labels)
                        
                self.manual_backward(cce_loss_tf)
                self.clip_gradients(opt_s1_tf, gradient_clip_val=self.gradient_clip)
                opt_s1_tf.step()
                opt_s1_tf.zero_grad()
                self.untoggle_optimizer(opt_s1_tf)

                self.toggle_optimizer(opt_s1_sf)
                sy = self.forward(x)
                sf_preds = sy['sf_preds']
                
                cce_loss_sf = F.cross_entropy(sf_preds[0], labels) + F.cross_entropy(sf_preds[1], labels) \
                            + F.cross_entropy(sf_preds[2], labels)
                        
                self.manual_backward(cce_loss_sf)
                self.clip_gradients(opt_s1_sf, gradient_clip_val=self.gradient_clip)
                opt_s1_sf.step()
                opt_s1_sf.zero_grad()
                self.untoggle_optimizer(opt_s1_sf)
            else:
                # train student + student filter
                self.toggle_optimizer(opt_s2)    
                 
                sy = self.forward(x)
                sf_reps = sy['sf_reps']
                tf_reps = sy['tf_reps']
                ord_loss = F.cross_entropy(sy['preds'], labels)
                dis_loss = torch.mean(torch.square(sf_reps[0]-tf_reps[0])) \
                         + torch.mean(torch.square(sf_reps[1]-tf_reps[1])) \
                         + torch.mean(torch.square(sf_reps[2]-tf_reps[2]))
                s_loss = self.alpha[0]*ord_loss + self.alpha[1]*dis_loss
                self.manual_backward(s_loss)
                self.clip_gradients(opt_s2, gradient_clip_val=self.gradient_clip)
                opt_s2.step()
                opt_s2.zero_grad()
                self.untoggle_optimizer(opt_s2)

            # if self.current_epoch % 10 == 0 and self.current_epoch > 100:
            #     self.alpha[1] = self.alpha[1] * 1.0

    
    def train_model(self,
                    epochs:int,
                    gradient_clip:Union[float,None],
                    train_dataloader:torch.utils.data.DataLoader,
                    val_dataloader:torch.utils.data.DataLoader,
                    n_rounds:int,
                    tf_step_ratio:float
                    )->None:
        self.gradient_clip = gradient_clip
        self.steps_per_round = int(epochs/n_rounds)
        self.tf_steps_per_round = tf_step_ratio * self.steps_per_round
        trainer = L.Trainer(min_epochs=epochs, max_epochs=epochs, gradient_clip_val=None)
        trainer.fit(model=self, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)

