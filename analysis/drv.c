#include <stdio.h>
#include "/mnt/user-data/uploads/uav_eval_v2/esp32/uav_classifier/uav_model.h"
int main(){float x[13];int n=0;FILE*f=fopen("X.txt","r");while(1){for(int i=0;i<13;i++) if(fscanf(f,"%f",&x[i])!=1) return 0; printf("%d\n",uav_predict(x,NULL));}}
